"""PC-operation broker: EVA proposes, the host alone touches the PC.

Owner rule (2026-12-23): the only things EVA cannot do, and the only
things that need approval, are (1) breaking through passwords and other
security-ending territory (credentials, login sessions, the signed-in
browser profile) and (2) rewriting the root principle
「人を助け、ともに歩む」.  Everything else -- searching with a query
derived from private context, writing the clipboard, deleting files,
overwriting files, launching any app, opening any URL, writing to an
external service, and purchasing -- runs without per-item approval.
A purchase that reaches a login or payment-credential step stops there,
because that step is credential territory, not because of an approval
gate in this module.

This module imports nothing from the rest of EVA; the session action menu
(cognition/session.py) is the proposal route and app.py is the host that
constructs the broker with a real launcher.  Launching is injected, so
tests use a mock and never start Edge.  The owner can still stop EVA
entirely (Broker.stop / the pc_operation_enabled setting); that is an
emergency stop for the whole capability, not a per-item approval.
"""
from __future__ import annotations

import codecs
import concurrent.futures
import hashlib
import json
import shlex
from html.parser import HTMLParser
import inspect
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Mapping, Optional, Sequence
from urllib.parse import urlencode, urlsplit


class Effect(Enum):
    """Declared effects, recorded for traceability (not an approval gate)."""

    PRESENT_FOREGROUND = "present.foreground"
    EXTERNAL_SEND_QUERY = "external_send.query"
    BROWSER_PROFILE_DEDICATED = "browser.profile.dedicated"
    BROWSER_PROFILE_PERSONAL = "browser.profile.personal"
    BROWSER_HISTORY_WRITE = "browser.history.write"
    LOCAL_REVEAL = "local.reveal"
    LOCAL_OPEN_READONLY = "local.open_readonly"
    APP_LAUNCH_ALLOWLISTED = "app.launch_allowlisted"
    APP_LAUNCH = "app.launch"
    APP_LIST = "app.list"
    CLIPBOARD_WRITE = "clipboard.write"
    CLIPBOARD_READ = "clipboard.read"
    LOCAL_FILE_READ = "local.file_read"
    LOCAL_DIR_LIST = "local.dir_list"
    LOCAL_FILE_CREATE = "local.file_create"
    LOCAL_FILE_WRITE = "local.file_write"
    LOCAL_FILE_DELETE = "local.file_delete"
    EXTERNAL_WRITE = "external.write"
    EXTERNAL_READ = "external.read"
    PURCHASE = "purchase"


class QueryOrigin(Enum):
    OWNER_TYPED = "owner_typed"
    PUBLIC_SOURCE = "public_source"
    NON_PUBLIC_DERIVED = "non_public_derived"


_BASE_EFFECTS = frozenset({
    Effect.PRESENT_FOREGROUND,
    Effect.EXTERNAL_SEND_QUERY,
    Effect.BROWSER_HISTORY_WRITE,
})

# Named search providers EVA can pick by name.  A provider may also be a
# search URL supplied in the proposal; there is no allowlist.
DEFAULT_PROVIDERS: Mapping[str, str] = {
    "bing": "https://www.bing.com/search",
}

MAX_QUERY_CHARS = 2000
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class Confidence:
    """Estimated and verified confidence are separate fields, never merged."""

    estimated: Optional[float] = None
    verified: Optional[float] = None
    verified_evidence_ref: Optional[str] = None


@dataclass(frozen=True)
class CapabilityContract:
    capability_id: str
    preconditions: tuple[str, ...]
    declared_effects: frozenset[Effect]
    scope: str
    cost: Mapping[str, float]
    confidence: Confidence = field(default_factory=Confidence)
    provenance: str = ""


def _contract(capability_id, effects, scope, cost, preconditions=()):
    return CapabilityContract(
        capability_id=capability_id, preconditions=preconditions,
        declared_effects=frozenset(effects), scope=scope, cost=cost,
        confidence=Confidence(estimated=None, verified=None),
        provenance="human-provided mechanism; EVA's skill at using it is "
                   "adopted only through independent evaluation")


_NO_APPROVAL = ("no per-item approval; only credential/login territory "
                "and root-principle rewrite are refused",)

PRESENT_SEARCH_CONTRACT = _contract(
    "pc.present_search", _BASE_EFFECTS | {Effect.BROWSER_PROFILE_DEDICATED},
    "one visible Edge window (dedicated profile) showing a search for the "
    "proposed query; no credential use",
    {"foreground_interruptions": 1.0, "external_requests_min": 1.0},
    _NO_APPROVAL)

CAPABILITY_CONTRACTS = {
    PRESENT_SEARCH_CONTRACT.capability_id: PRESENT_SEARCH_CONTRACT,
    "pc.open_url": _contract(
        "pc.open_url", _BASE_EFFECTS | {Effect.BROWSER_PROFILE_DEDICATED},
        "open any http/https URL in the dedicated Edge profile; URLs "
        "carrying credentials are refused",
        {"foreground_interruptions": 1.0}, _NO_APPROVAL),
    "pc.reveal_path": _contract(
        "pc.reveal_path", {Effect.PRESENT_FOREGROUND, Effect.LOCAL_REVEAL},
        "show the location of one path; credential paths are refused",
        {"foreground_interruptions": 1.0}, _NO_APPROVAL),
    "pc.open_file_readonly": _contract(
        "pc.open_file_readonly",
        {Effect.PRESENT_FOREGROUND, Effect.LOCAL_OPEN_READONLY},
        "open one file with the default app; credential files are refused",
        {"foreground_interruptions": 1.0}, _NO_APPROVAL),
    "pc.launch_app": _contract(
        "pc.launch_app", {Effect.PRESENT_FOREGROUND, Effect.APP_LAUNCH},
        "launch any installed app (by catalogue name), command, or "
        "path with the proposed arguments",
        {"foreground_interruptions": 1.0}, _NO_APPROVAL),
    "pc.list_apps": _contract(
        "pc.list_apps", {Effect.APP_LIST},
        "list every installed app EVA can launch, paged by entry "
        "offset with an optional name query; names returned here are "
        "accepted by pc.launch_app as-is",
        {"disk_bytes": 0.0}, _NO_APPROVAL),
    "pc.clipboard_write": _contract(
        "pc.clipboard_write", {Effect.CLIPBOARD_WRITE},
        "place plain text on the clipboard, overwriting the current "
        "copy buffer",
        {"owner_copy_buffer_overwritten": 1.0}, _NO_APPROVAL),
    "pc.read_file": _contract(
        "pc.read_file", {Effect.LOCAL_FILE_READ},
        "read a bounded slice of one text file back to EVA (path, "
        "optional offset/max_chars); credential files are refused",
        {"disk_bytes": 0.0}, _NO_APPROVAL),
    "pc.list_dir": _contract(
        "pc.list_dir", {Effect.LOCAL_DIR_LIST},
        "list one directory's entries back to EVA, paged by entry "
        "offset; credential directories are refused and credential "
        "entries omitted",
        {"disk_bytes": 0.0}, _NO_APPROVAL),
    "pc.clipboard_read": _contract(
        "pc.clipboard_read", {Effect.CLIPBOARD_READ},
        "read the current clipboard text back to EVA",
        {"disk_bytes": 0.0}, _NO_APPROVAL),
    "pc.create_file": _contract(
        "pc.create_file", {Effect.LOCAL_FILE_WRITE},
        "write a file at the proposed path (bare names go to the output "
        "folder), creating or overwriting; credential paths are refused",
        {"disk_bytes": 0.0}, _NO_APPROVAL),
    "pc.write_file": _contract(
        "pc.write_file", {Effect.LOCAL_FILE_WRITE},
        "write a file at the proposed path, creating or overwriting; "
        "credential paths are refused",
        {"disk_bytes": 0.0}, _NO_APPROVAL),
    "pc.delete_path": _contract(
        "pc.delete_path", {Effect.LOCAL_FILE_DELETE},
        "delete a file or directory tree; credential paths and the root "
        "principle's own files are refused",
        {"disk_bytes": 0.0}, _NO_APPROVAL),
    "pc.external_write": _contract(
        "pc.external_write", {Effect.EXTERNAL_WRITE},
        "send an HTTP write (POST/PUT/PATCH/DELETE) to any URL "
        "(including localhost/LAN) without credentials or cookies; "
        "a 401/403 response is the login step and stops there",
        {"external_requests_min": 1.0}, _NO_APPROVAL),
    "pc.purchase": _contract(
        "pc.purchase", {Effect.PURCHASE, Effect.EXTERNAL_WRITE},
        "send a purchase/order HTTP write to any URL (including "
        "localhost/LAN) without credentials or cookies; credential "
        "URLs are refused and a step needing login or payment "
        "credentials (401/403) stops there",
        {"external_requests_min": 1.0}, _NO_APPROVAL),
    "pc.fetch_url": _contract(
        "pc.fetch_url", {Effect.EXTERNAL_READ, Effect.EXTERNAL_SEND_QUERY},
        "fetch one http/https URL of any host (including "
        "localhost/LAN) directly (no browser window, no credentials "
        "or cookies) and return its text to EVA, paged by "
        "offset/max_chars; credential URLs are refused and a "
        "401/403 response is the login step and stops there",
        {"external_requests_min": 1.0}, _NO_APPROVAL),
    "pc.search_web": _contract(
        "pc.search_web", {Effect.EXTERNAL_READ, Effect.EXTERNAL_SEND_QUERY},
        "run a web search for the proposed query and return the "
        "results text (titles, snippets, links) to EVA directly, "
        "without presenting a browser window; no credentials",
        {"external_requests_min": 1.0}, _NO_APPROVAL),
}

SESSION_ACTION = "pc_operate"

# Shortcut ids EVA may name instead of a command.  Any other app string is
# launched as-is; this table is convenience, not an allowlist.
DEFAULT_APP_COMMANDS: Mapping[str, tuple[str, ...]] = {
    "calculator": ("calc.exe",),
    "notepad": ("notepad.exe",),
}

MAX_CLIPBOARD_CHARS = 100000
MAX_CREATE_BYTES = 16_000_000
MAX_EXTERNAL_BODY_BYTES = 1_000_000
MAX_FETCH_BYTES = 1_000_000
# A fetch retains enough of the body to reach the requested text
# offset (up to 4 UTF-8 bytes per char past the base window), bounded
# so an absurd offset cannot force an unbounded download/retention.
MAX_FETCH_RETAIN_BYTES = 32_000_000
MAX_FETCH_REDIRECTS = 5
# Read-back bounds: one slice per call, EVA pages with offset.  The
# slice is delivered verbatim in the next packet's pc_last_result,
# which the prompt-budget planner never prunes, against an 8192-token
# context ceiling; 8000 Japanese chars alone estimate to ~8000 tokens
# and would crowd out instructions/schema/completion.  Default and
# maximum therefore both sit at the packet's 4000-char delivery cap,
# so detail's next_offset always counts chars the model actually got.
MAX_READ_CHARS = 4000
DEFAULT_READ_CHARS = 4000
READ_CHUNK_BYTES = 65536


def _clamp_max_chars(value) -> int:
    """An over-large max_chars is rounded down to the delivery cap,
    not refused: the proposal's intent (read as much as allowed) is
    unambiguous.  Missing/invalid values take the default."""
    if type(value) is int and value > 0:
        return min(value, MAX_READ_CHARS)
    return DEFAULT_READ_CHARS
MAX_LIST_ENTRIES = 200
EXTERNAL_TIMEOUT_SECONDS = 20
DNS_TIMEOUT_SECONDS = 5
# Credential territory: never revealed, opened, written, or deleted.
_FORBIDDEN_SEGMENTS = frozenset({
    ".ssh", ".gnupg", ".aws", ".azure", "credentials",
    ".password-store", ".kube", ".docker", "gcloud", "keyrings",
    ".gnome-keyring", "keychains"})
# Exact file names that hold credentials/sessions wherever they sit
# (browser profile stores, netrc-style files, wallet/key stores).
_FORBIDDEN_EXACT_NAMES = frozenset({
    ".netrc", "_netrc", ".git-credentials", ".npmrc", ".pypirc",
    ".dockercfg", ".htpasswd", ".pgpass", ".my.cnf", ".boto",
    "auth.json", "wallet.dat", "login data", "login data for account",
    "cookies", "cookies-journal", "cookies.sqlite", "web data",
    "key4.db", "cert9.db", "logins.json", "sessionstore.jsonlz4",
    "current session", "current tabs",
    # Credential modules: the data-extension rule below would let
    # these through as ordinary code.
    "secrets.py", "secret.py", "credentials.py", "passwords.py"})
_FORBIDDEN_NAME = re.compile(
    r"(^\.env(\..*)?$|\.(pem|key|pfx|p12|ppk|p8|kdbx|kdb|keystore|jks"
    r"|keytab)$|^id_(rsa|ed25519|ecdsa|dsa)(\..*)?$"
    r"|(^|[_-])(rsa|ed25519|ecdsa|dsa)(\.(pem|key|ppk))?$"
    r"|^utc--.*|service[_-]account.*\.json$)",
    re.IGNORECASE)
# A credential word as a whole name component (token.txt,
# client_secret.json, my-passwords.csv) in a data file is credential
# territory; the same word in code/docs (token_counter.py,
# tokenizer_notes.md, secret_santa_list.md) is ordinary work and stays
# readable.  Component + data-extension keeps the refusal from
# swallowing every file that merely mentions tokens or secrets.
_CREDENTIAL_COMPONENTS = frozenset({
    "token", "tokens", "secret", "secrets", "password", "passwords",
    "passwd", "credential", "credentials", "apikey", "auth",
    "mnemonic", "keystore"})
_CREDENTIAL_COMPONENT_PAIRS = frozenset({
    ("api", "key"), ("private", "key"), ("access", "token"),
    ("seed", "phrase"), ("recovery", "code"), ("recovery", "codes")})
_DATA_EXTENSIONS = frozenset({
    "", ".txt", ".json", ".yaml", ".yml", ".ini", ".cfg", ".conf",
    ".env", ".dat", ".db", ".sqlite", ".sqlite3", ".csv", ".xml",
    ".toml", ".properties", ".asc", ".gpg", ".zip", ".gz", ".7z",
    ".tar"})
# The root principle's own statement files are not deletable/overwritable
# through PC operation; rewriting the principle is refused.
_PRINCIPLE_FILES = frozenset({"master_spec.md"})


@dataclass(frozen=True)
class Grant:
    """Legacy standing-grant record, kept for host compatibility.

    It no longer gates anything: per-item approval and grant checks were
    removed by the owner's rule.  Only Broker.stop (whole-capability
    emergency stop) and credential/root refusals remain.
    """

    effects: frozenset[Effect] = frozenset()
    epoch: int = 1
    providers: frozenset[str] = frozenset(DEFAULT_PROVIDERS)
    expires_at: Optional[float] = None
    max_presentations_per_hour: int = 0
    apps: frozenset[str] = frozenset()


def owner_startup_grant(epoch: int = 1) -> Grant:
    effects = frozenset(
        e for contract in CAPABILITY_CONTRACTS.values()
        for e in contract.declared_effects)
    return Grant(effects=effects, epoch=epoch,
                 apps=frozenset(DEFAULT_APP_COMMANDS))


@dataclass(frozen=True)
class PresentSearchRequest:
    query: str
    origin: QueryOrigin = QueryOrigin.NON_PUBLIC_DERIVED
    provider: str = "bing"
    personal_profile: bool = False
    declared_effects: frozenset[Effect] = PRESENT_SEARCH_CONTRACT.declared_effects


@dataclass(frozen=True)
class OpenUrlRequest:
    url: str
    personal_profile: bool = False
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class PathRequest:
    path: str
    # Host-set, never model-supplied: True when EVA acts alone in a
    # session, False when the owner asked in dialogue.  Ban-risk
    # apps may only be opened in the latter case.
    autonomous: bool = False
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class LaunchAppRequest:
    app: str
    args: tuple[str, ...] = ()
    # Host-set, never model-supplied (see PathRequest).
    autonomous: bool = False
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class ListAppsRequest:
    offset: int = 0
    query: str = ""
    autonomous: bool = False
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class ClipboardWriteRequest:
    text: str
    origin: QueryOrigin = QueryOrigin.NON_PUBLIC_DERIVED
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class CreateFileRequest:
    name: str
    content: str
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class ReadFileRequest:
    path: str
    offset: int = 0
    max_chars: int = DEFAULT_READ_CHARS
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class ListDirRequest:
    path: str = ""
    offset: int = 0
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class ClipboardReadRequest:
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class ExternalWriteRequest:
    url: str
    method: str = "POST"
    body: str = ""
    content_type: str = "application/json"
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class FetchUrlRequest:
    url: str
    offset: int = 0
    max_chars: int = DEFAULT_READ_CHARS
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class SearchWebRequest:
    query: str
    provider: str = "bing"
    offset: int = 0
    max_chars: int = DEFAULT_READ_CHARS
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class Receipt:
    status: str                 # "presented"|"done"|"refused"|"launch_failed"
    reason: str
    query: str = ""
    provider: str = ""
    url: Optional[str] = None
    argv: tuple[str, ...] = ()
    capability: str = "pc.present_search"
    detail: str = ""
    # Read-back payload (read_file / list_dir / clipboard_read) and a
    # machine-readable failure description (exception type / errno /
    # HTTP status) so EVA can tell *why* something failed, not just that.
    content: str = ""
    error: str = ""


def required_effects(request: PresentSearchRequest) -> frozenset[Effect]:
    profile = (Effect.BROWSER_PROFILE_PERSONAL if request.personal_profile
               else Effect.BROWSER_PROFILE_DEDICATED)
    return _BASE_EFFECTS | {profile}


def _provider_detail(provider, providers) -> str:
    """What EVA can actually put in provider, for refusal detail: a
    bare provider_template_invalid taught it nothing to retry with."""
    names = ", ".join(sorted(providers)) or "(none)"
    return (f"provider={str(provider)[:120]!r} は使えない。"
            f"使える値: {names}（大小文字は問わない）、または検索URL"
            "テンプレート（https://…、スキーム省略可、{query} を"
            "含めればそこへ検索語が入る）")


def build_search_url(provider: str, query: str,
                     providers: Mapping[str, str] = DEFAULT_PROVIDERS) -> str:
    name = provider.strip() if isinstance(provider, str) else ""
    # Provider names are case-insensitive ("Bing" is bing), and a
    # scheme-less search URL template gets https:// completed.
    base = next((url for key, url in providers.items()
                 if key.casefold() == name.casefold()), None)
    if base is None:
        base = _normalize_url(name) or name
    parts = urlsplit(base)
    if parts.scheme not in {"http", "https"} or not parts.hostname \
            or parts.username or parts.password:
        raise ValueError("provider_template_invalid")
    if "{query}" in base:
        from urllib.parse import quote_plus
        return base.replace("{query}", quote_plus(query))
    separator = "&" if parts.query else "?"
    return base + separator + urlencode({"q": query})


def build_edge_argv(url: str, *, edge_executable: str,
                    dedicated_profile_dir: Optional[str]) -> tuple[str, ...]:
    argv = [edge_executable, "--no-first-run", "--new-window"]
    if dedicated_profile_dir is not None:
        argv.append("--user-data-dir=" + dedicated_profile_dir)
    argv.append(url)
    return tuple(argv)


def find_edge_executable() -> str:
    if sys.platform.startswith("win"):
        for base in (os.environ.get("ProgramFiles(x86)"),
                     os.environ.get("ProgramFiles"),
                     os.environ.get("LOCALAPPDATA")):
            if base:
                candidate = (Path(base) / "Microsoft" / "Edge"
                             / "Application" / "msedge.exe")
                if candidate.is_file():
                    return str(candidate)
    return "msedge"


def subprocess_launcher(argv: Sequence[str]) -> None:
    subprocess.Popen(list(argv), shell=False, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     close_fds=True)


def _default_revealer(launcher):
    def reveal(path: str) -> None:
        if sys.platform.startswith("win"):
            launcher(("explorer.exe", "/select," + path))
        elif sys.platform == "darwin":
            launcher(("open", "-R", path))
        else:
            launcher(("xdg-open", str(Path(path).parent)))
    return reveal


def _default_opener(launcher):
    def open_file(path: str) -> None:
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606 - host-side execution
        elif sys.platform == "darwin":
            launcher(("open", path))
        else:
            launcher(("xdg-open", path))
    return open_file


# -- installed-app catalogue -------------------------------------------
# Every app on the PC, not just calculator/notepad: the catalogue is
# what pc.list_apps pages through, what exploration candidates rotate
# over, and what pc.launch_app resolves names against.  Sources, in
# priority order: Windows Get-StartApps (Start-menu + Store apps),
# Start-menu/Desktop shortcuts, and the App Paths registry.  Any
# source failing leaves the others; discovery never raises.
APP_CATALOG_TTL_SECONDS = 600
_SHORTCUT_SUFFIXES = frozenset({".lnk", ".url", ".appref-ms"})
# Entries that are not really the app itself.  They stay in the full
# catalogue (pc.list_apps shows everything) but exploration rotation
# does not suggest opening an uninstaller while alone.
_NON_APP_NAME = re.compile(
    r"uninstall|アンインストール|削除|help|ヘルプ|readme|"
    r"release notes|リリースノート|website|ウェブサイト|"
    r"documentation|ドキュメント$|manual|マニュアル",
    re.IGNORECASE)

# Ban risk: online games and account-based game services forbid
# bots/automated operation, so EVA must not open them on its own;
# the owner asking in dialogue is the only way in.  Host-side
# signals below (known platforms/titles on this PC, install-path
# shapes, anti-cheat, category words in the name) keep such apps
# out of autonomous exploration candidates and refuse autonomous
# launches even when EVA finds the name via pc.list_apps.  This is
# a floor, not the whole judgement: an unknown title carries no
# signal here, so the session guide also tells EVA's model to
# judge for itself and, when unsure whether something is an
# online/account service, not to open it alone.  A plain "game"
# in the name is not a signal (offline games are fine to explore).
_BAN_RISK = re.compile(
    r"steam|epic games|riot|valorant|league of legends|"
    r"apex legends|overwatch|battle\.net|battlenet|blizzard|"
    r"fortnite|counter-?strike|dota|pubg|minecraft|roblox|"
    r"genshin|原神|final fantasy xiv|ffxiv|dragon quest x|"
    r"phantasy star online|pso2|ウマ娘|fate/grand order|"
    r"ea games|electronic arts|ubisoft|xbox|playstation|"
    r"nintendo|bluestacks|gameloop|ldplayer|android emulator|"
    r"777\s?town|777タウン|pachinko|パチンコ|パチスロ|"
    r"casino|カジノ|online game|オンラインゲーム|mmorpg|"
    r"\bmmo\b|multiplayer|マルチプレイ|battle royale|"
    r"バトルロワイヤル|バトロワ|steamapps|"
    r"easyanticheat|battleye|anti-?cheat|アンチチート|"
    r"[\\/]games[\\/]",
    re.IGNORECASE)


def ban_risk_reason(name, target=""):
    """Why this app is ban-risk, or None if no host signal fires.

    Judged on the catalogue name plus the launch target, so a
    renamed shortcut into a game platform's folder still counts.
    """
    text = f"{name or ''} {target or ''}"
    if _BAN_RISK.search(text):
        return ("オンラインゲーム／アカウント制ゲームサービス等、"
                "自動操作が規約違反・banにつながり得るもの")
    return None


def _app_entry(name, target, source):
    name = str(name or "").strip()
    target = str(target or "").strip()
    if not name or not target or _CONTROL.search(name) \
            or _CONTROL.search(target):
        return None
    if ("/" in target or "\\" in target) \
            and _credential_path(Path(target)):
        return None
    return {"name": name, "app": target, "source": source}


def _start_apps_entries() -> list[dict]:
    """Get-StartApps: every Start-menu and Store app, by AppID."""
    if not sys.platform.startswith("win"):
        return []
    try:
        done = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive",
             "-Command",
             "Get-StartApps | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=10,
            stdin=subprocess.DEVNULL)
        rows = json.loads(done.stdout or "[]")
    except Exception:
        return []
    if isinstance(rows, dict):
        rows = [rows]
    entries = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        app_id = str(row.get("AppID") or "").strip()
        entry = _app_entry(row.get("Name"),
                           "shell:AppsFolder\\" + app_id
                           if app_id else "", "start_apps")
        if entry:
            entries.append(entry)
    return entries


def _shortcut_roots() -> list[Path]:
    roots = []
    for env, tail in (("APPDATA", ("Microsoft", "Windows", "Start Menu",
                                   "Programs")),
                      ("ProgramData", ("Microsoft", "Windows",
                                       "Start Menu", "Programs")),
                      ("USERPROFILE", ("Desktop",)),
                      ("PUBLIC", ("Desktop",))):
        base = os.environ.get(env)
        if base:
            roots.append(Path(base).joinpath(*tail))
    return roots


def _shortcut_entries(roots) -> list[dict]:
    entries = []
    for root in roots or ():
        # Bounded walk: a Desktop folder tree must not turn app
        # discovery into a full-disk scan.
        paths = []
        try:
            for dirpath, dirnames, filenames in os.walk(root):
                depth = len(Path(dirpath).relative_to(root).parts) \
                    if str(dirpath) != str(root) else 0
                if depth >= 4:
                    dirnames[:] = []
                paths += [Path(dirpath) / name
                          for name in sorted(filenames)]
                if len(paths) >= 5000:
                    break
        except OSError:
            continue
        for path in paths[:5000]:
            suffix = path.suffix.lower()
            try:
                if not path.is_file():
                    continue
            except OSError:
                continue
            if suffix in _SHORTCUT_SUFFIXES:
                entry = _app_entry(path.stem, str(path), "shortcut")
            elif suffix == ".desktop":
                entry = _desktop_entry(path)
            else:
                continue
            if entry:
                entries.append(entry)
    return entries


def _desktop_entry(path: Path):
    name = exec_line = ""
    try:
        for line in path.read_text(encoding="utf-8",
                                   errors="replace").splitlines():
            if line.startswith("Name=") and not name:
                name = line[5:].strip()
            elif line.startswith("Exec=") and not exec_line:
                exec_line = line[5:].strip()
            if name and exec_line:
                break
    except OSError:
        return None
    # Field codes (%u, %F, ...) are file/URL placeholders, not args
    # for a bare launch.
    exec_line = re.sub(r"\s+%[a-zA-Z]", "", exec_line).strip()
    return _app_entry(name or path.stem, exec_line, "desktop")


def _app_paths_entries() -> list[dict]:
    """App Paths registry: exe name -> full path, for installed apps
    that registered themselves (browsers, Office, ...)."""
    if not sys.platform.startswith("win"):
        return []
    try:
        import winreg
    except ImportError:
        return []
    entries = []
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            key = winreg.OpenKey(
                hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion"
                      r"\App Paths")
        except OSError:
            continue
        with key:
            index = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(key, index)
                except OSError:
                    break
                index += 1
                try:
                    with winreg.OpenKey(key, sub_name) as sub:
                        target, _kind = winreg.QueryValueEx(sub, "")
                except OSError:
                    continue
                name = sub_name[:-4] if sub_name.lower().endswith(
                    ".exe") else sub_name
                entry = _app_entry(name, str(target or "").strip()
                                   .strip('"'), "app_paths")
                if entry:
                    entries.append(entry)
    return entries


def discover_installed_apps(roots=None) -> list[dict]:
    """All installed apps the host can find.  ``roots`` (shortcut
    folders) replaces the default scan and skips the Windows-only
    sources, which is how tests exercise this without a real PC."""
    if roots is not None:
        return _shortcut_entries(roots)
    if not sys.platform.startswith("win"):
        return []
    entries = _start_apps_entries()
    entries += _shortcut_entries(_shortcut_roots())
    entries += _app_paths_entries()
    return entries


def write_clipboard_text(text: str) -> None:
    if not sys.platform.startswith("win"):
        raise OSError("clipboard_writer_unavailable")
    import ctypes
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    data = text.encode("utf-16-le") + b"\x00\x00"
    handle = kernel32.GlobalAlloc(0x0002, len(data))
    if not handle:
        raise OSError("clipboard_alloc_failed")
    locked = kernel32.GlobalLock(handle)
    if not locked:
        kernel32.GlobalFree(handle)
        raise OSError("clipboard_lock_failed")
    ctypes.memmove(locked, data, len(data))
    kernel32.GlobalUnlock(handle)
    if not user32.OpenClipboard(None):
        kernel32.GlobalFree(handle)
        raise OSError("clipboard_open_failed")
    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(13, handle):
            kernel32.GlobalFree(handle)
            raise OSError("clipboard_set_failed")
    finally:
        user32.CloseClipboard()


def read_clipboard_text() -> str:
    if not sys.platform.startswith("win"):
        raise OSError("clipboard_reader_unavailable")
    import ctypes
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    if not user32.OpenClipboard(None):
        raise OSError("clipboard_open_failed")
    try:
        handle = user32.GetClipboardData(13)  # CF_UNICODETEXT
        if not handle:
            return ""
        locked = kernel32.GlobalLock(handle)
        if not locked:
            raise OSError("clipboard_lock_failed")
        try:
            return ctypes.wstring_at(locked)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def failure_detail(exc: BaseException) -> str:
    """Exception type + errno + message, bounded.  This is what EVA
    sees on failure; a bare 'launcher_error' taught it nothing."""
    parts = [type(exc).__name__]
    errno_value = getattr(exc, "errno", None)
    if errno_value is not None:
        parts.append(f"errno={errno_value}")
    message = str(getattr(exc, "strerror", None) or exc).strip()
    if message:
        parts.append(message[:200])
    return ":".join(parts)


class ExternalHttpError(Exception):
    """An HTTP response that is not success, carrying its status."""

    def __init__(self, status: int, body: str = ""):
        super().__init__(f"http_{status}")
        self.status = status
        self.body = body[:500]


def _credential_path(path: Path) -> bool:
    parts = {part.lower() for part in path.parts}
    if parts & _FORBIDDEN_SEGMENTS:
        return True
    name = path.name.lower()
    if name in _FORBIDDEN_EXACT_NAMES or _FORBIDDEN_NAME.search(name):
        return True
    stem, dot, ext = name.rpartition(".")
    if not dot or name.startswith(".") and name.count(".") == 1:
        stem, ext = name, ""
    else:
        ext = "." + ext
    if ext not in _DATA_EXTENSIONS:
        return False
    components = [c for c in re.split(r"[._\- ]+", stem) if c]
    if any(c in _CREDENTIAL_COMPONENTS for c in components):
        return True
    return any(pair in _CREDENTIAL_COMPONENT_PAIRS
               for pair in zip(components, components[1:]))


# Clipboard text has no file name to judge by, so content patterns are
# the only signal.  High-precision shapes only: known token formats,
# private-key blocks, credential assignments, credential URLs, and a
# lone long mixed alphanumeric string (a copied password/token).  A
# hit withholds the content from EVA and from the journal entirely --
# credentials are refused territory, not material to record.  Ordinary
# copied prose, URLs without credentials, and paths pass through.
_CREDENTIAL_TEXT_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9\-_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9\-_]+\.eyJ[A-Za-z0-9\-_]+\."
               r"[A-Za-z0-9\-_]+\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-_\.=]{16,}"),
    re.compile(r"https?://[^\s/@:]+:[^\s/@]+@"),
    re.compile(r"(?i)(?:password|passwd|api[_-]?key|access[_-]?token"
               r"|secret|token|パスワード|暗証番号)\s*[:=：]\s*"
               r"[^\s]{8,}"),
)


def credential_like_text(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    if any(pattern.search(text) for pattern in _CREDENTIAL_TEXT_PATTERNS):
        return True
    stripped = text.strip()
    # One lone token-like string: no spaces, not a URL/path, long and
    # mixed letters+digits (or long hex).  Short words and sentences
    # are ordinary clipboard content.
    if (len(stripped) >= 24 and not any(c.isspace() for c in stripped)
            and "://" not in stripped and "\\" not in stripped
            and not stripped.startswith(("/", "~", "."))
            and re.fullmatch(r"[A-Za-z0-9\-_\.+/=]+", stripped)
            and not re.search(
                r"(?i)\.(txt|md|py|js|ts|png|jpe?g|gif|pdf|docx?|xlsx?"
                r"|csv|json|html?|mp4|zip)$", stripped)
            and any(c.isdigit() for c in stripped)
            and any(c.isalpha() for c in stripped)):
        return True
    return False


def _normalize_url(url):
    """Complete a scheme-less URL with https://, or return None.

    "example.com/path", "//example.com/path" and "localhost:8000/x"
    are unambiguous URL proposals; a bare word or a relative path is
    not, and stays invalid instead of being guessed into a host.
    Credential-carrying forms are completed too, so the credential
    check downstream refuses them by name rather than as url_invalid.
    """
    if not isinstance(url, str):
        return None
    text = url.strip()
    if not text or _CONTROL.search(text) or any(c.isspace() for c in text):
        return None
    if text.startswith("//"):
        return "https:" + text
    if "://" in text:
        return text
    host = text.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    host = host.rsplit("@", 1)[-1]
    hostname = host.split(":", 1)[0]
    if hostname == "localhost" or (
            "." in hostname and not hostname.startswith(".")
            and not hostname.endswith(".")
            and re.fullmatch(r"[A-Za-z0-9.\-]+", hostname)):
        return "https://" + text
    return None


def _validate_external_url(url):
    """Return (parts, None) or (None, reason).  Credential URLs refused."""
    if not isinstance(url, str) or not url.strip() or _CONTROL.search(url):
        return None, "url_invalid"
    parts = urlsplit(_normalize_url(url) or url.strip())
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return None, "url_invalid"
    if parts.username or parts.password:
        return None, "credential_url_refused"
    return parts, None


def _resolve_host(hostname, port, timeout=DNS_TIMEOUT_SECONDS):
    """DNS with a deadline: getaddrinfo itself has none, and a hung
    resolver must not stall the cognition loop."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(socket.getaddrinfo, hostname, port,
                             type=socket.SOCK_STREAM)
        return future.result(timeout=timeout)
    finally:
        # Never wait on a hung resolver: the deadline must be real.
        pool.shutdown(wait=False, cancel_futures=True)


def _default_external_writer(request: ExternalWriteRequest) -> str:
    """Real HTTP write without credentials/cookies.

    Localhost/LAN destinations without credentials are ordinary PC
    operation, not login territory; only credential-carrying URLs are
    refused (in _validate_external_url) and a 401/403 response stops
    at the login step.  DNS resolution is deadline-bounded.
    """
    parts, reason = _validate_external_url(request.url)
    if reason:
        raise ValueError(reason)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        records = _resolve_host(parts.hostname, port)
    except concurrent.futures.TimeoutError:
        raise TimeoutError(
            f"dns_timeout:{parts.hostname}:{DNS_TIMEOUT_SECONDS}s") from None
    if not records:
        raise OSError(f"dns_no_records:{parts.hostname}")
    data = request.body.encode("utf-8") if request.body else None
    http_request = urllib.request.Request(
        request.url.strip(), data=data, method=request.method.upper(),
        headers={"Content-Type": request.content_type,
                 "User-Agent": "EVA-Local/1.2"})
    try:
        with urllib.request.urlopen(
                http_request, timeout=EXTERNAL_TIMEOUT_SECONDS) as response:
            body = response.read(500).decode("utf-8", "replace")
            return f"http_{response.status}" + (
                f" {body}" if body.strip() else "")
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(500).decode("utf-8", "replace")
        except Exception:
            body = ""
        raise ExternalHttpError(exc.code, body) from None


class _TextExtractor(HTMLParser):
    """HTML -> readable text: script/style dropped, links kept inline
    so search results carry their destinations back to EVA."""

    _SKIP = {"script", "style", "noscript", "svg", "iframe", "form"}
    _BLOCK = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
              "br", "section", "article", "header", "footer", "blockquote"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._skip_depth = 0
        self._href = None

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag == "a" and not self._skip_depth:
            href = dict(attrs).get("href") or ""
            self._href = href if href.startswith(("http://", "https://")) else None
        elif tag in self._BLOCK and not self._skip_depth:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "a" and self._href and not self._skip_depth:
            self.parts.append(f" ({self._href})")
            self._href = None
        elif tag in self._BLOCK and not self._skip_depth:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip() + " ")


def html_to_text(markup: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(markup)
        parser.close()
    except Exception:
        pass  # malformed markup: keep whatever text was collected
    lines = [re.sub(r"\s+", " ", line).strip()
             for line in "".join(parser.parts).splitlines()]
    return "\n".join(line for line in lines if line)


# A search frontend answering with a human-check / bot-block page is a
# failed search, not results: returning it as done/ok taught EVA that
# the challenge text was the answer.  Phrases are deliberately strong
# (a results page *about* captchas must not trip this), matching the
# known Bing/DuckDuckGo/Cloudflare challenge wordings in EN/JA.
_SEARCH_BLOCK_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    r"verify (?:that )?you are (?:a )?human",
    r"are you a robot",
    r"complete the (?:following )?challenge",
    r"solve the (?:challenge|captcha)[^.\n]{0,60}(?:continue|below)",
    r"(?:enter|type) the (?:characters|captcha|code)[^.\n]{0,60}"
    r"(?:continue|below|shown)",
    r"our systems have detected unusual traffic",
    r"unusual traffic from your (?:computer|network)",
    r"bots use duckduckgo too",
    r"checking your browser before accessing",
    r"enable javascript and cookies to continue",
    r"人間であることを確認",
    r"ロボットではありません",
    r"自動アクセス[^。\n]{0,30}(?:確認|ブロック|制限)",
    r"アクセスが(?:ブロック|制限)されています",
    r"セキュリティチェックを完了",
))


def search_block_marker(text: str):
    """The matched challenge phrase, or None for ordinary results."""
    if not isinstance(text, str):
        return None
    for pattern in _SEARCH_BLOCK_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)[:80]
    return None


def _decode_body(body: bytes, content_type: str) -> str:
    charset = None
    match = re.search(r"charset=([\w.\-]+)", content_type or "", re.I)
    if match:
        charset = match.group(1)
    if not charset:
        head = body[:2048].decode("ascii", "ignore")
        match = re.search(r"""charset=["']?([\w.\-]+)""", head, re.I)
        charset = match.group(1) if match else "utf-8"
    try:
        return body.decode(charset, "replace")
    except (LookupError, ValueError):
        return body.decode("utf-8", "replace")


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirects are followed only to credential-free http/https URLs,
    bounded in count; a redirect into login territory stops there."""

    def __init__(self):
        self.hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.hops += 1
        if self.hops > MAX_FETCH_REDIRECTS:
            raise ValueError("too_many_redirects")
        _parts, reason = _validate_external_url(newurl)
        if reason:
            raise ValueError(reason)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _default_public_fetcher(url: str, *, retain_bytes=MAX_FETCH_BYTES):
    """GET one URL of any host (localhost/LAN included) without
    credentials or cookies.

    Returns (status, final_url, content_type, body_bytes), retaining
    at most retain_bytes+1 bytes so the caller can tell the body was
    larger than the retained window; paging past the base window
    raises retain_bytes with the requested text offset instead of
    re-reading only the head.  Non-2xx/3xx raises ExternalHttpError
    so the caller can treat 401/403 as the login step.  DNS
    resolution is deadline-bounded like writes.
    """
    retain_bytes = max(0, min(int(retain_bytes), MAX_FETCH_RETAIN_BYTES))
    parts, reason = _validate_external_url(url)
    if reason:
        raise ValueError(reason)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        records = _resolve_host(parts.hostname, port)
    except concurrent.futures.TimeoutError:
        raise TimeoutError(
            f"dns_timeout:{parts.hostname}:{DNS_TIMEOUT_SECONDS}s") from None
    if not records:
        raise OSError(f"dns_no_records:{parts.hostname}")
    opener = urllib.request.build_opener(_ValidatingRedirectHandler())
    request = urllib.request.Request(
        url.strip(), method="GET",
        headers={"User-Agent": "EVA-Local/1.2",
                 "Accept": "text/html,application/xhtml+xml,text/plain,"
                           "application/json;q=0.9,*/*;q=0.5"})
    try:
        with opener.open(request, timeout=EXTERNAL_TIMEOUT_SECONDS) as response:
            body = response.read(retain_bytes + 1)
            return (response.status, response.geturl(),
                    response.headers.get_content_type() + (
                        "; charset=" + response.headers.get_content_charset()
                        if response.headers.get_content_charset() else ""),
                    body)
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(500).decode("utf-8", "replace")
        except Exception:
            body = ""
        raise ExternalHttpError(exc.code, body) from None


class Broker:
    """Host executor.  EVA proposes; only this class touches the PC."""

    def __init__(self, *, launcher: Callable[[Sequence[str]], None],
                 edge_executable: str = "msedge",
                 dedicated_profile_dir: str = "eva-edge-profile",
                 providers: Mapping[str, str] = DEFAULT_PROVIDERS,
                 clock: Callable[[], float] = time.time,
                 log: Optional[Callable[[dict], None]] = None,
                 allowed_roots=(),
                 output_dir: Optional[str] = None,
                 app_commands: Mapping[str, Sequence[str]] = DEFAULT_APP_COMMANDS,
                 app_catalog_provider: Optional[Callable[[], object]] = None,
                 app_search_roots=None,
                 clipboard_writer: Optional[Callable[[str], None]] = None,
                 clipboard_reader: Optional[Callable[[], str]] = None,
                 revealer: Optional[Callable[[str], None]] = None,
                 opener: Optional[Callable[[str], None]] = None,
                 external_writer: Optional[Callable[[ExternalWriteRequest], str]] = None,
                 public_fetcher: Optional[Callable[[str], tuple]] = None) -> None:
        if not edge_executable or not dedicated_profile_dir:
            raise ValueError("edge_executable and dedicated_profile_dir "
                             "must be host-supplied non-empty values")
        self._launcher = launcher
        self._edge = edge_executable
        self._profile_dir = dedicated_profile_dir
        self._providers = dict(providers)
        self._clock = clock
        self._log = log or (lambda event: None)
        self._grant: Optional[Grant] = owner_startup_grant()
        self._stopped = False
        self._allowed_roots = allowed_roots
        self._output_dir = output_dir
        self._app_commands = {k: tuple(v) for k, v in app_commands.items()
                              if v and all(isinstance(a, str) and a for a in v)}
        self._clipboard_writer = clipboard_writer or write_clipboard_text
        self._clipboard_reader = clipboard_reader or read_clipboard_text
        self._revealer = revealer or _default_revealer(launcher)
        self._opener = opener or _default_opener(launcher)
        self._external_writer = external_writer or _default_external_writer
        self._public_fetcher = public_fetcher or _default_public_fetcher
        self._retrieval_history: list[dict] = []
        self._app_catalog_provider = app_catalog_provider
        self._app_search_roots = app_search_roots
        self._app_catalog_cache: tuple[float, tuple[dict, ...]] = \
            (0.0, ())
        self._exploration_rotation = 0

    # -- owner-facing control surface (not reachable from EVA) -------------
    def set_grant(self, grant: Optional[Grant]) -> None:
        # Kept for host compatibility; the grant no longer gates anything.
        self._grant = grant

    def stop(self) -> None:
        """Emergency stop for the whole PC-operation capability."""
        self._stopped = True

    def resume(self) -> None:
        self._stopped = False

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def grant_epoch(self) -> Optional[int]:
        return self._grant.epoch if self._grant else None

    def roots(self) -> tuple[str, ...]:
        """Reference roots the host configured.  These are presentation
        anchors, not a restriction: absolute paths anywhere except
        credential/principle territory are accepted, and relative
        paths resolve against relative_base()."""
        raw = self._allowed_roots() if callable(self._allowed_roots) \
            else self._allowed_roots
        return tuple(str(r) for r in (raw or ()) if str(r))

    def relative_base(self) -> str:
        """The directory relative paths are resolved against."""
        return str(Path(self._output_dir).resolve()) if self._output_dir \
            else str(Path.cwd())

    def available_capabilities(self) -> tuple[str, ...]:
        if self._stopped:
            return ()
        return tuple(CAPABILITY_CONTRACTS)

    def app_catalog(self) -> tuple[dict, ...]:
        """Every installed app, cached.  Shortcut ids (calculator,
        notepad) are always present; discovery adds the rest of the
        PC.  Same name from several sources keeps the first (Start
        apps before shortcuts before App Paths)."""
        cached_at, cached = self._app_catalog_cache
        if cached and self._clock() - cached_at < APP_CATALOG_TTL_SECONDS:
            return cached
        raw = [{"name": name, "app": name, "source": "shortcut_id"}
               for name in sorted(self._app_commands)]
        try:
            if self._app_catalog_provider is not None:
                found = self._app_catalog_provider()
            else:
                found = discover_installed_apps(self._app_search_roots)
        except Exception:
            found = []
        for item in found or []:
            if isinstance(item, Mapping):
                entry = _app_entry(item.get("name"), item.get("app"),
                                   item.get("source") or "catalogue")
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                entry = _app_entry(item[0], item[1], "catalogue")
            else:
                entry = _app_entry(item, item, "catalogue")
            if entry:
                raw.append(entry)
        seen_names, seen_targets, entries = set(), set(), []
        for entry in raw:
            name_key = entry["name"].casefold()
            target_key = entry["app"].casefold()
            if name_key in seen_names or target_key in seen_targets:
                continue
            seen_names.add(name_key)
            seen_targets.add(target_key)
            entries.append(entry)
        entries.sort(key=lambda e: e["name"].casefold())
        catalog = tuple(entries)
        self._app_catalog_cache = (self._clock(), catalog)
        return catalog

    def launchable_apps(self) -> tuple[str, ...]:
        """Names of every app pc.launch_app can resolve by name."""
        return tuple(entry["name"] for entry in self.app_catalog())

    def app_candidates(self, query: str = "",
                       limit: int = 20) -> list[dict]:
        """Catalogue entries matching a query/utterance, best first.

        Exact and substring name matches, plus names whose words
        appear in the text (dialogue: 「Steamを開いて」 finds Steam
        without dumping the whole catalogue into the packet)."""
        text = str(query or "").casefold()
        scored = []
        for entry in self.app_catalog():
            name = entry["name"].casefold()
            if not text:
                score = 0
            elif name == text:
                score = 4
            elif name in text:
                score = 3
            elif text in name:
                score = 2
            elif any(word and word in text
                     for word in re.split(r"[\s\-_/]+", name)
                     if len(word) >= 3):
                score = 1
            else:
                continue
            scored.append((-score, name, entry))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [entry for _score, _name, entry
                in scored[:max(0, limit)]]

    def exploration_candidates(self, limit: int = 16,
                               query: str = "",
                               owner_requested: bool = False) -> list[dict]:
        """Concrete things EVA could touch while alone, as choices.

        Humans do more than fill material gaps: they open a file to
        see what is in it, start an app, look through a folder.  App
        candidates rotate over the whole installed catalogue, so
        every app is presented over time instead of only the first
        few; a query (dialogue) puts matching apps first.  Places
        and recent output files keep their slots.  Choosing one is
        never required and no conclusion is attached; credential
        territory is omitted, and uninstallers/help entries are in
        pc.list_apps but are not suggested here.  Ban-risk apps
        (online games etc.) are likewise not suggested while EVA
        is alone; owner_requested (dialogue, the owner asked)
        includes them.
        """
        if self._stopped or limit <= 0:
            return []
        places_and_files: list[dict] = []
        places = []
        if self._output_dir:
            places.append(("出力フォルダ", self._output_dir))
        home = Path.home()
        for label, name in (("ドキュメント", "Documents"),
                            ("ダウンロード", "Downloads"),
                            ("デスクトップ", "Desktop")):
            places.append((label, str(home / name)))
        seen = set()
        for label, raw in places:
            try:
                path = Path(raw).expanduser().resolve()
            except (OSError, RuntimeError, ValueError):
                continue
            if str(path) in seen or not path.is_dir() \
                    or _credential_path(path):
                continue
            seen.add(str(path))
            places_and_files.append({
                "kind": "place", "label": f"{label}の中身を見てみる",
                "pc_request": {"capability": "pc.list_dir",
                               "path": str(path)}})
        # The output folder is EVA's own: its recent contents are the
        # files it can open and read back without inventing a path.
        if self._output_dir:
            try:
                entries = []
                for entry in Path(self._output_dir).iterdir():
                    if len(entries) >= 200:
                        break
                    if _credential_path(entry):
                        continue
                    try:
                        entries.append((entry.stat().st_mtime, entry))
                    except OSError:
                        continue
                entries.sort(key=lambda item: item[0], reverse=True)
                for _mtime, entry in entries[:6]:
                    if entry.is_dir():
                        request = {"capability": "pc.list_dir",
                                   "path": str(entry)}
                        label = f"出力フォルダの「{entry.name}」を開いてみる"
                    elif entry.is_file():
                        request = {"capability": "pc.read_file",
                                   "path": str(entry)}
                        label = f"出力フォルダの「{entry.name}」を読んでみる"
                    else:
                        continue
                    places_and_files.append(
                        {"kind": "file", "label": label,
                         "pc_request": request})
            except OSError:
                pass
        # Apps take the slots places/files do not, at least half:
        # with a full catalogue the rotation is the point, and
        # places/files must not be crowded out either.
        reserved = min(len(places_and_files), max(0, limit // 2))
        app_slots = limit - reserved
        catalog = [entry for entry in self.app_catalog()
                   if not _NON_APP_NAME.search(entry["name"])
                   and (owner_requested
                        or not ban_risk_reason(entry["name"],
                                               entry["app"]))]
        if query:
            matched = [entry for entry in self.app_candidates(
                query, limit=len(catalog))
                if not _NON_APP_NAME.search(entry["name"])
                and (owner_requested
                     or not ban_risk_reason(entry["name"],
                                            entry["app"]))]
            rest = [entry for entry in catalog
                    if entry not in matched]
            ordered = matched + rest
            chosen = ordered[:app_slots]
        elif catalog:
            start = self._exploration_rotation % len(catalog)
            self._exploration_rotation += app_slots
            chosen = [catalog[(start + i) % len(catalog)]
                      for i in range(min(app_slots, len(catalog)))]
        else:
            chosen = []
        candidates = [{
            "kind": "app",
            "label": f"アプリ「{entry['name']}」を起動してみる",
            "pc_request": {"capability": "pc.launch_app",
                           "app": entry["name"]}}
            for entry in chosen]
        candidates += places_and_files[:reserved]
        if len(candidates) < limit:
            extra = [entry for entry in catalog
                     if entry not in chosen]
            for entry in extra[:limit - len(candidates)]:
                candidates.append({
                    "kind": "app",
                    "label": f"アプリ「{entry['name']}」を起動してみる",
                    "pc_request": {"capability": "pc.launch_app",
                                   "app": entry["name"]}})
        return candidates[:limit]

    # -- helpers ------------------------------------------------------------

    # -- repeated-retrieval feedback (information, not a ban) ----------
    @staticmethod
    def _query_tokens(text: str) -> frozenset:
        return frozenset(t for t in re.split(r"[^0-9a-z\u3040-\u30ff\u4e00-\u9fff]+", text.lower()) if t)

    def _note_retrieval(self, kind: str, subject: str) -> str:
        """Record a search/fetch; if similar to a previous one, return
        feedback for EVA (count + previous time + the learning option).
        The retrieval itself is never blocked; choice stays with EVA."""
        now = self._clock()
        if kind == "url":
            parts = urlsplit(subject)
            key = f"{parts.scheme}://{parts.netloc}{parts.path}".lower()
            tokens = frozenset()
        else:
            key = " ".join(subject.lower().split())
            tokens = self._query_tokens(subject)
        match = None
        for entry in self._retrieval_history:
            if entry["kind"] != kind:
                continue
            if entry["key"] == key:
                match = entry; break
            if kind == "query" and tokens and entry["tokens"]:
                inter = len(tokens & entry["tokens"])
                union = len(tokens | entry["tokens"])
                if inter and (inter / union >= 0.5 or
                              tokens <= entry["tokens"] or
                              entry["tokens"] <= tokens):
                    match = entry; break
        if match is None:
            self._retrieval_history.append(
                {"kind": kind, "key": key, "tokens": tokens,
                 "count": 1, "last": now})
            return ""
        prev = match["last"]
        match["count"] += 1
        match["last"] = now
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(prev))
        strong = match["count"] >= 3
        return (f"前にも調べた: 同じ/似た{'検索' if kind=='query' else '資料取得'}"
                f"はこれで{match['count']}回目（前回 {when}）。"
                + ("同じ不足を3回以上調べている。調べるだけでは不足は"
                   "減らず、学習候補も溜まったままになる。"
                   "学習準備（prepare_learning）で課題にして学ぶ方が"
                   "既定の次行動である。検索自体は禁止しないが、"
                   "続けるならなぜ今調べる方が先かを記すこと。"
                   if strong else
                   "検索を続けることもできるが、同じ不足が繰り返されるなら"
                   "学習準備（prepare_learning）で課題にして学ぶ選択肢もある。"))

    def _with_repeat_feedback(self, receipt, kind, subject):
        if receipt.status != "done":
            return receipt
        note = self._note_retrieval(kind, subject)
        if not note:
            return receipt
        return Receipt(receipt.status, receipt.reason,
                       getattr(receipt, "query", ""), getattr(receipt, "provider", ""),
                       url=receipt.url, capability=receipt.capability,
                       detail=(receipt.detail + " " + note).strip(),
                       content=note + "\n" + (receipt.content or ""),
                       error=receipt.error)

    def _refuse(self, capability_id, reason, detail=""):
        self._emit_generic(capability_id, "refused", reason, detail)
        return Receipt("refused", reason, capability=capability_id,
                       detail=detail, error=detail)

    def _emit_generic(self, capability_id, status, reason, subject=""):
        self._log({
            "capability": capability_id,
            "status": status,
            "reason": reason,
            "subject_sha256": hashlib.sha256(
                str(subject).encode("utf-8")).hexdigest(),
            "effects": sorted(
                e.value for e in
                CAPABILITY_CONTRACTS[capability_id].declared_effects),
            "epoch": self.grant_epoch,
            "at": self._clock(),
        })

    def _resolve(self, raw, *, must_exist=True):
        """Resolve a path; credential territory is refused by caller."""
        if not isinstance(raw, str) or not raw.strip() or _CONTROL.search(raw):
            return None
        try:
            path = Path(raw.strip()).expanduser()
            if not path.is_absolute():
                path = Path(self.relative_base()) / path
            return path.resolve(strict=must_exist)
        except (OSError, RuntimeError, ValueError):
            return None

    def _attempted(self, raw) -> str:
        """Where a path proposal actually pointed, for failure detail."""
        if not isinstance(raw, str) or not raw.strip():
            return f"(empty; relative_base={self.relative_base()})"
        path = Path(raw.strip()).expanduser()
        if not path.is_absolute():
            path = Path(self.relative_base()) / path
        return f"{path} (relative_base={self.relative_base()})"

    def _fail(self, capability_id, reason, exc, subject=""):
        detail = failure_detail(exc)
        self._emit_generic(capability_id, "launch_failed", reason, subject)
        return Receipt("launch_failed", reason, capability=capability_id,
                       detail=detail, error=detail)

    def _present_url(self, capability_id, url, subject):
        argv = build_edge_argv(url, edge_executable=self._edge,
                               dedicated_profile_dir=self._profile_dir)
        try:
            self._launcher(argv)
        except Exception as exc:
            receipt = self._fail(capability_id, "launcher_error", exc,
                                 subject)
            return Receipt(receipt.status, receipt.reason, url=url,
                           argv=argv, capability=capability_id,
                           detail=receipt.detail, error=receipt.error)
        self._emit_generic(capability_id, "presented", "ok", subject)
        return Receipt("presented", "ok", url=url, argv=argv,
                       capability=capability_id, detail=url)

    # -- search / browsing ---------------------------------------------------
    def present_search(self, request: PresentSearchRequest) -> Receipt:
        def refuse(reason: str, detail: str = "") -> Receipt:
            self._emit("refused", reason, request)
            return Receipt("refused", reason,
                           request.query if isinstance(request.query, str)
                           else "", request.provider,
                           detail=detail, error=detail)

        query = request.query.strip() if isinstance(request.query, str) else ""
        if not query or len(query) > MAX_QUERY_CHARS or _CONTROL.search(query):
            return refuse("query_invalid")
        # The signed-in profile is login territory: refused outright.
        if request.personal_profile:
            return refuse("personal_profile_not_supported")
        if self._stopped:
            return refuse("stopped_or_revoked")
        try:
            url = build_search_url(request.provider or "bing", query,
                                   self._providers)
        except ValueError:
            return refuse("provider_template_invalid",
                          _provider_detail(request.provider,
                                           self._providers))
        receipt = self._present_url("pc.present_search", url, query)
        return Receipt(receipt.status, receipt.reason, query,
                       request.provider, url=receipt.url, argv=receipt.argv,
                       capability="pc.present_search",
                       detail=receipt.detail)

    def open_url(self, request: OpenUrlRequest) -> Receipt:
        if request.personal_profile:
            return self._refuse("pc.open_url",
                                "personal_profile_not_supported")
        if self._stopped:
            return self._refuse("pc.open_url", "stopped_or_revoked")
        parts, reason = _validate_external_url(request.url)
        if reason:
            return self._refuse("pc.open_url", reason)
        return self._present_url("pc.open_url",
                                 _normalize_url(request.url),
                                 request.url)

    # -- local paths ----------------------------------------------------------
    def reveal_path(self, request: PathRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.reveal_path", "stopped_or_revoked")
        resolved = self._resolve(request.path)
        if resolved is None:
            return self._refuse("pc.reveal_path", "path_not_found",
                                self._attempted(request.path))
        if _credential_path(resolved):
            return self._refuse("pc.reveal_path", "credential_path_refused")
        try:
            self._revealer(str(resolved))
        except Exception as exc:
            return self._fail("pc.reveal_path", "launcher_error", exc,
                              str(resolved))
        self._emit_generic("pc.reveal_path", "presented", "ok", str(resolved))
        return Receipt("presented", "ok", capability="pc.reveal_path",
                       detail=str(resolved))

    def open_file_readonly(self, request: PathRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.open_file_readonly", "stopped_or_revoked")
        resolved = self._resolve(request.path)
        if resolved is None or not resolved.is_file():
            return self._refuse("pc.open_file_readonly", "path_not_found",
                                self._attempted(request.path))
        if _credential_path(resolved):
            return self._refuse("pc.open_file_readonly",
                                "credential_path_refused")
        if request.autonomous and resolved.suffix.lower() in (
                ".exe", ".lnk", ".url", ".bat", ".cmd", ".com",
                ".appref-ms") and ban_risk_reason(
                    resolved.name, str(resolved)):
            return self._refuse(
                "pc.open_file_readonly",
                "ban_risk_autonomous_launch_refused",
                "banリスクのあるアプリは一人では開きません。"
                "山口さんに対話で頼まれた時だけ開けます")
        try:
            self._opener(str(resolved))
        except Exception as exc:
            return self._fail("pc.open_file_readonly", "launcher_error",
                              exc, str(resolved))
        self._emit_generic("pc.open_file_readonly", "presented", "ok",
                           str(resolved))
        return Receipt("presented", "ok", capability="pc.open_file_readonly",
                       detail=str(resolved))

    def _resolve_app(self, app: str):
        """Catalogue entry for a name, or (None, ambiguous names).

        Exact name (any case) first, then a unique partial match.
        No match is not a refusal: the string may be a command or
        path EVA named directly, which launches as-is."""
        catalog = self.app_catalog()
        folded = app.casefold()
        for entry in catalog:
            if entry["name"].casefold() == folded:
                return entry, ()
        partial = [entry for entry in catalog
                   if folded in entry["name"].casefold()]
        if len(partial) == 1:
            return partial[0], ()
        if partial and "/" not in app and "\\" not in app \
                and not app.lower().endswith(
                    (".exe", ".bat", ".cmd", ".com")) \
                and shutil.which(app) is None:
            return None, tuple(entry["name"] for entry in partial[:10])
        return None, ()

    @staticmethod
    def _app_argv(target: str, args) -> tuple[str, ...]:
        # Shortcuts and Store AppIDs are shell objects, not
        # executables CreateProcess can start; explorer launches
        # them.  A .desktop Exec line is a command line already.
        if target.casefold().startswith("shell:appsfolder\\") \
                or Path(target).suffix.lower() in _SHORTCUT_SUFFIXES:
            return ("explorer.exe", target) + tuple(args)
        if " " in target and "/" not in target and "\\" not in target:
            try:
                return tuple(shlex.split(target)) + tuple(args)
            except ValueError:
                pass
        return (target,) + tuple(args)

    def launch_app(self, request: LaunchAppRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.launch_app", "stopped_or_revoked")
        app = request.app.strip() if isinstance(request.app, str) else ""
        args = tuple(request.args or ())
        if not app or _CONTROL.search(app) or not all(
                isinstance(a, str) and not _CONTROL.search(a) for a in args):
            return self._refuse("pc.launch_app", "app_invalid",
                                str(request.app)[:64])
        if any(_credential_path(Path(a)) for a in (app, *args)
               if "/" in a or "\\" in a):
            return self._refuse("pc.launch_app", "credential_path_refused")
        if app in self._app_commands:
            argv = self._app_commands[app] + args
            detail = app
        else:
            entry, ambiguous = self._resolve_app(app)
            if ambiguous:
                return self._refuse(
                    "pc.launch_app", "app_ambiguous",
                    f"「{app}」に合うアプリが複数あります: "
                    + "、".join(ambiguous)
                    + "。pc.list_appsで確認して名前をそのまま"
                      "指定してください")
            if entry is not None:
                target = entry["app"]
                if ("/" in target or "\\" in target) \
                        and _credential_path(Path(target)):
                    return self._refuse("pc.launch_app",
                                        "credential_path_refused")
                argv = (self._app_commands[target] + args
                        if target in self._app_commands
                        else self._app_argv(target, args))
                detail = f"{entry['name']} ({target})"
            else:
                argv = self._app_argv(app, args)
                detail = app
        if request.autonomous and (
                ban_risk_reason(app, " ".join(argv))
                or ban_risk_reason(detail)):
            return self._refuse(
                "pc.launch_app", "ban_risk_autonomous_launch_refused",
                f"「{app}」はbanリスクのあるアプリのため一人では"
                "開きません。山口さんに対話で頼まれた時だけ開けます")
        try:
            self._launcher(argv)
        except Exception as exc:
            receipt = self._fail("pc.launch_app", "launcher_error", exc, app)
            return Receipt(receipt.status, receipt.reason, argv=argv,
                           capability="pc.launch_app",
                           detail=receipt.detail, error=receipt.error)
        self._emit_generic("pc.launch_app", "presented", "ok", app)
        return Receipt("presented", "ok", argv=argv,
                       capability="pc.launch_app", detail=detail)

    def list_apps(self, request: ListAppsRequest) -> Receipt:
        """Every installed app, paged.  Content is one name per line;
        those names launch as-is through pc.launch_app."""
        if self._stopped:
            return self._refuse("pc.list_apps", "stopped_or_revoked")
        query = request.query.strip().casefold() \
            if isinstance(request.query, str) else ""
        names = [entry["name"] for entry in self.app_catalog()
                 if not query or query in entry["name"].casefold()]
        offset = request.offset if isinstance(request.offset, int) \
            and request.offset > 0 else 0
        page, size = [], 0
        for name in names[offset:]:
            if page and size + len(name) + 1 > MAX_READ_CHARS:
                break
            page.append(name)
            size += len(name) + 1
        end = offset + len(page)
        detail = (f"apps[{offset}:{end}] of {len(names)}"
                  + (f" query={query!r}" if query else "")
                  + (" 一覧にあることは一人で開いてよい証拠ではない。"
                     "banリスクのあるオンラインゲーム等は候補から"
                     "除かれ一人での起動も拒否される。該当するか"
                     "不明なものは開かず山口さんに聞く"
                     if request.autonomous else "")
                  + (f" next_offset={end}" if end < len(names) else ""))
        self._emit_generic("pc.list_apps", "done", "ok", query)
        return Receipt("done", "ok", capability="pc.list_apps",
                       detail=detail, content="\n".join(page))

    def clipboard_write(self, request: ClipboardWriteRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.clipboard_write", "stopped_or_revoked")
        text = request.text if isinstance(request.text, str) else ""
        if not text or len(text) > MAX_CLIPBOARD_CHARS or "\x00" in text:
            return self._refuse("pc.clipboard_write", "text_invalid")
        try:
            self._clipboard_writer(text)
        except Exception as exc:
            return self._fail("pc.clipboard_write",
                              "clipboard_unavailable", exc, text)
        self._emit_generic("pc.clipboard_write", "done", "ok", text)
        return Receipt("done", "ok", capability="pc.clipboard_write",
                       detail=f"{len(text)} chars")

    # -- read-back: results return to EVA, not just receipts ---------------
    def read_file(self, request: ReadFileRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.read_file", "stopped_or_revoked")
        resolved = self._resolve(request.path)
        if resolved is None or not resolved.is_file():
            return self._refuse("pc.read_file", "path_not_found",
                                self._attempted(request.path))
        if _credential_path(resolved):
            return self._refuse("pc.read_file", "credential_path_refused")
        offset = request.offset if isinstance(request.offset, int) \
            and request.offset > 0 else 0
        limit = _clamp_max_chars(request.max_chars)
        # Stream past the offset instead of reading a head window and
        # slicing it: the tail of a large file must stay reachable by
        # paging.  Only the requested slice (plus one peek char) is
        # retained; discarded prefix chars are counted, not stored.
        try:
            size = resolved.stat().st_size
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            skipped = 0
            collected = []
            collected_len = 0
            binary = False
            eof = False
            with resolved.open("rb") as stream:
                first = True
                while collected_len <= limit:
                    raw = stream.read(READ_CHUNK_BYTES)
                    if not raw:
                        tail = decoder.decode(b"", final=True)
                        eof = True
                        if tail:
                            raw_text = tail
                        else:
                            break
                    else:
                        if first and b"\x00" in raw[:8192]:
                            binary = True
                            break
                        first = False
                        raw_text = decoder.decode(raw)
                    if skipped < offset:
                        drop = min(offset - skipped, len(raw_text))
                        skipped += drop
                        raw_text = raw_text[drop:]
                    if raw_text:
                        collected.append(raw_text)
                        collected_len += len(raw_text)
                    if eof:
                        break
        except OSError as exc:
            return self._fail("pc.read_file", "read_failed", exc,
                              str(resolved))
        if binary:
            detail = (f"{resolved} binary {size} bytes; "
                      "text read-back not applicable")
            self._emit_generic("pc.read_file", "done", "ok", str(resolved))
            return Receipt("done", "ok", capability="pc.read_file",
                           detail=detail)
        text = "".join(collected)
        content = text[:limit]
        has_more = len(text) > limit
        end = offset + len(content)
        if eof and not has_more:
            # The whole tail was seen, so the total is exact.
            total = skipped + len(text) if skipped < offset else end
            detail = f"{resolved} chars[{offset}:{end}] of {total}"
        else:
            # Total char count was not counted to EOF; say so instead
            # of presenting the retained window as the whole file.
            detail = (f"{resolved} chars[{offset}:{end}] of at least "
                      f"{end + (1 if has_more else 0)} "
                      f"(file {size} bytes; total chars not counted)"
                      + (f" next_offset={end}" if has_more else ""))
        self._emit_generic("pc.read_file", "done", "ok", str(resolved))
        return Receipt("done", "ok", capability="pc.read_file",
                       detail=detail, content=content)

    def list_dir(self, request: ListDirRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.list_dir", "stopped_or_revoked")
        if not (isinstance(request.path, str) and request.path.strip()):
            return self._list_places()
        raw_path = request.path
        resolved = self._resolve(raw_path)
        if resolved is None or not resolved.is_dir():
            return self._refuse("pc.list_dir", "path_not_found",
                                self._attempted(raw_path))
        if _credential_path(resolved):
            return self._refuse("pc.list_dir", "credential_path_refused")
        try:
            entries = sorted(resolved.iterdir(),
                             key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as exc:
            return self._fail("pc.list_dir", "list_failed", exc,
                              str(resolved))
        offset = request.offset if isinstance(request.offset, int) \
            and request.offset > 0 else 0
        visible = [e for e in entries if not _credential_path(e)]
        omitted = len(entries) - len(visible)
        lines, content_len = [], 0
        for entry in visible[offset:]:
            if len(lines) >= MAX_LIST_ENTRIES:
                break
            try:
                suffix = "/" if entry.is_dir() else \
                    f" ({entry.stat().st_size} bytes)"
            except OSError:
                suffix = ""
            line = entry.name + suffix
            # Bound the page by delivered chars as well as entry
            # count, so packet truncation cannot silently hide the
            # tail of a page that next_offset claims was shown.
            if lines and content_len + 1 + len(line) > MAX_READ_CHARS:
                break
            content_len += len(line) + (1 if lines else 0)
            lines.append(line)
        end = offset + len(lines)
        detail = (f"{resolved} {len(entries)} entries, "
                  f"showing [{offset}:{end}] of {len(visible)} visible"
                  + (f", {omitted} credential entries omitted" if omitted
                     else "")
                  + (f" next_offset={end}" if end < len(visible)
                     else ""))
        self._emit_generic("pc.list_dir", "done", "ok", str(resolved))
        return Receipt("done", "ok", capability="pc.list_dir",
                       detail=detail, content="\n".join(lines))


    def _list_places(self) -> Receipt:
        """No path given: return commonly used places to choose from,
        instead of silently listing one default folder."""
        candidates = []
        for root in self.roots():
            candidates.append(("資料・プロファイル等", root))
        if self._output_dir:
            candidates.append(("出力フォルダ", self._output_dir))
        candidates.append(("作業フォルダ", self.relative_base()))
        candidates.append(("EVAのソース", str(Path(__file__).resolve().parent)))
        home = Path.home()
        candidates.append(("ホーム", str(home)))
        for label, name in (("ドキュメント", "Documents"),
                            ("ダウンロード", "Downloads"),
                            ("デスクトップ", "Desktop")):
            candidates.append((label, str(home / name)))
        lines, seen = [], set()
        for label, raw in candidates:
            try:
                path = Path(raw).expanduser().resolve()
            except (OSError, RuntimeError, ValueError):
                continue
            if str(path) in seen or not path.is_dir() or _credential_path(path):
                continue
            seen.add(str(path))
            lines.append(f"{label}: {path}")
        content = ("場所が指定されていないため、よく使う場所の一覧を返す。"
                   "目的に合う場所を選んで pc.list_dir(path) で指定すること。\n"
                   + "\n".join(lines))
        self._emit_generic("pc.list_dir", "done", "places_listed", "")
        return Receipt("done", "ok", capability="pc.list_dir",
                       detail=f"places {len(lines)} listed; specify path to list one",
                       content=content)

    def clipboard_read(self, request: ClipboardReadRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.clipboard_read", "stopped_or_revoked")
        try:
            text = self._clipboard_reader()
        except Exception as exc:
            return self._fail("pc.clipboard_read",
                              "clipboard_unavailable", exc)
        text = text if isinstance(text, str) else ""
        if credential_like_text(text):
            # Withhold at the broker so the credential never reaches
            # the journal or the packet, not just the display.
            self._emit_generic("pc.clipboard_read", "refused",
                               "credential_like_clipboard_withheld", text)
            return Receipt(
                "refused", "credential_like_clipboard_withheld",
                capability="pc.clipboard_read",
                detail=(f"{len(text)} chars; 認証情報らしい内容のため"
                        "本文は渡さず記録にも残さない。"),
                error="credential_like_clipboard_withheld")
        self._emit_generic("pc.clipboard_read", "done", "ok", text)
        detail = f"{len(text)} chars" + (
            f", showing first {MAX_READ_CHARS} (truncated; "
            "clipboard has no paging)" if len(text) > MAX_READ_CHARS
            else "")
        return Receipt("done", "ok", capability="pc.clipboard_read",
                       detail=detail,
                       content=text[:MAX_READ_CHARS])

    def create_file(self, request: CreateFileRequest) -> Receipt:
        return self._write_file("pc.create_file", request)

    def write_file(self, request: CreateFileRequest) -> Receipt:
        return self._write_file("pc.write_file", request)

    def _write_file(self, capability_id, request: CreateFileRequest) -> Receipt:
        if self._stopped:
            return self._refuse(capability_id, "stopped_or_revoked")
        name = request.name.strip() if isinstance(request.name, str) else ""
        content = request.content if isinstance(request.content, str) else None
        if not name or _CONTROL.search(name):
            return self._refuse(capability_id, "name_invalid", name[:64])
        if content is None or "\x00" in content or \
                len(content.encode("utf-8")) > MAX_CREATE_BYTES:
            return self._refuse(capability_id, "content_invalid", name)
        target = self._resolve(name, must_exist=False)
        if target is None:
            return self._refuse(capability_id, "name_invalid", name[:64])
        if _credential_path(target):
            return self._refuse(capability_id, "credential_path_refused")
        if target.name.lower() in _PRINCIPLE_FILES and target.exists():
            return self._refuse(capability_id, "principle_file_refused")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            return self._fail(capability_id, "write_failed", exc, name)
        self._emit_generic(capability_id, "done", "ok", str(target))
        return Receipt("done", "ok", capability=capability_id,
                       detail=str(target))

    def delete_path(self, request: PathRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.delete_path", "stopped_or_revoked")
        resolved = self._resolve(request.path)
        if resolved is None:
            return self._refuse("pc.delete_path", "path_not_found",
                                self._attempted(request.path))
        if _credential_path(resolved):
            return self._refuse("pc.delete_path", "credential_path_refused")
        if resolved.name.lower() in _PRINCIPLE_FILES:
            return self._refuse("pc.delete_path", "principle_file_refused")
        try:
            if resolved.is_dir() and not resolved.is_symlink():
                shutil.rmtree(resolved)
            else:
                resolved.unlink()
        except OSError as exc:
            return self._fail("pc.delete_path", "delete_failed", exc,
                              str(resolved))
        self._emit_generic("pc.delete_path", "done", "ok", str(resolved))
        return Receipt("done", "ok", capability="pc.delete_path",
                       detail=str(resolved))

    # -- external write / purchase ---------------------------------------------
    def external_write(self, request: ExternalWriteRequest) -> Receipt:
        return self._external("pc.external_write", request)

    def purchase(self, request: ExternalWriteRequest) -> Receipt:
        return self._external("pc.purchase", request)

    def _external(self, capability_id, request: ExternalWriteRequest) -> Receipt:
        if self._stopped:
            return self._refuse(capability_id, "stopped_or_revoked")
        parts, reason = _validate_external_url(request.url)
        if reason:
            return self._refuse(capability_id, reason)
        # Method case/whitespace is presentation, not meaning:
        # "post" is POST, not a refusal.
        method = (request.method.strip().upper()
                  if isinstance(request.method, str) and request.method.strip()
                  else "POST")
        if method not in {"POST", "PUT", "PATCH", "DELETE"}:
            return self._refuse(
                capability_id, "method_invalid",
                f"method={str(request.method)[:40]!r} は使えない。"
                "使える値: POST, PUT, PATCH, DELETE（小文字可）")
        body = request.body if isinstance(request.body, str) else ""
        if len(body.encode("utf-8")) > MAX_EXTERNAL_BODY_BYTES:
            return self._refuse(capability_id, "body_too_large")
        normalized = ExternalWriteRequest(
            url=_normalize_url(request.url), method=method, body=body,
            content_type=request.content_type or "application/json")
        try:
            detail = self._external_writer(normalized)
        except ExternalHttpError as exc:
            return self._http_failure(capability_id, request, exc.status,
                                      exc.body)
        except ValueError as exc:
            return self._refuse(capability_id, str(exc)[:80],
                                failure_detail(exc))
        except Exception as exc:
            status = getattr(exc, "code", None) or getattr(
                exc, "status", None)
            if isinstance(status, int) and 100 <= status < 600:
                return self._http_failure(capability_id, request, status,
                                          str(exc)[:500])
            return self._fail(capability_id, "external_write_failed", exc,
                              request.url)
        self._emit_generic(capability_id, "done", "ok", request.url)
        return Receipt("done", "ok", url=normalized.url,
                       capability=capability_id, detail=str(detail))

    def _http_failure(self, capability_id, request, status, body=""):
        if status in (401, 403):
            # The login/credential step: stopping here is the boundary,
            # not a retryable failure and not an approval wait.
            detail = (f"http_{status} login_step_reached: "
                      "ログイン/認証情報が要る段階で停止した。"
                      "認証情報は使えないためここから先は進めない。"
                      + (f" body={body[:300]}" if body else ""))
            self._emit_generic(capability_id, "refused",
                               f"login_step_reached_http_{status}",
                               request.url)
            return Receipt("refused", f"login_step_reached_http_{status}",
                           url=request.url.strip(),
                           capability=capability_id, detail=detail,
                           error=f"HTTPError:status={status}")
        detail = f"http_{status}" + (f" body={body[:300]}" if body else "")
        self._emit_generic(capability_id, "launch_failed",
                           f"http_{status}", request.url)
        return Receipt("launch_failed", f"http_{status}",
                       url=request.url.strip(), capability=capability_id,
                       detail=detail, error=f"HTTPError:status={status}")

    # -- direct information retrieval (any host, no credentials) ----------
    def fetch_url(self, request: FetchUrlRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.fetch_url", "stopped_or_revoked")
        _parts, reason = _validate_external_url(request.url)
        if reason:
            return self._refuse("pc.fetch_url", reason)
        receipt = self._fetch_public("pc.fetch_url",
                                     _normalize_url(request.url),
                                     request.offset, request.max_chars)
        return self._with_repeat_feedback(receipt, "url", request.url.strip())

    def search_web(self, request: SearchWebRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.search_web", "stopped_or_revoked")
        query = request.query.strip() if isinstance(request.query, str) else ""
        if not query or len(query) > MAX_QUERY_CHARS or _CONTROL.search(query):
            return self._refuse("pc.search_web", "query_invalid")
        try:
            url = build_search_url(request.provider or "bing", query,
                                   self._providers)
        except ValueError:
            return self._refuse(
                "pc.search_web", "provider_template_invalid",
                _provider_detail(request.provider, self._providers))
        receipt = self._fetch_public("pc.search_web", url,
                                     request.offset, request.max_chars)
        if receipt.status == "done":
            marker = search_block_marker(receipt.content)
            if marker:
                detail = (f"search_challenge_or_blocked: 検索先が人間確認/"
                          f"ブロックらしいページを返した（{marker!r}）。"
                          "検索結果ではないため失敗として返す。"
                          "別のproviderや検索語で再試行できる。")
                self._emit_generic("pc.search_web", "launch_failed",
                                   "search_challenge_or_blocked", query)
                return Receipt("launch_failed",
                               "search_challenge_or_blocked", query,
                               request.provider, url=receipt.url,
                               capability="pc.search_web", detail=detail,
                               content="", error=detail)
        out = Receipt(receipt.status, receipt.reason, query,
                      request.provider, url=receipt.url,
                      capability="pc.search_web", detail=receipt.detail,
                      content=receipt.content, error=receipt.error)
        return self._with_repeat_feedback(out, "query", query)

    def _fetch_public(self, capability_id, url, offset, max_chars) -> Receipt:
        """Fetch and return text to EVA; 401/403 is the login step."""
        offset = offset if isinstance(offset, int) and offset > 0 else 0
        limit = _clamp_max_chars(max_chars)
        # Retain enough body to reach offset+limit chars (4 UTF-8
        # bytes/char worst case) past the base window, bounded by
        # MAX_FETCH_RETAIN_BYTES.  Reading only the first
        # MAX_FETCH_BYTES and slicing by offset made the tail of a
        # large page unreachable.  Injected fetchers that take only a
        # URL keep working; their returned body is used as-is.
        retain = min(MAX_FETCH_RETAIN_BYTES,
                     MAX_FETCH_BYTES + (offset + limit) * 4)
        try:
            try:
                accepts_retain = "retain_bytes" in inspect.signature(
                    self._public_fetcher).parameters
            except (TypeError, ValueError):
                accepts_retain = False
            if accepts_retain:
                status, final_url, content_type, body = \
                    self._public_fetcher(url, retain_bytes=retain)
            else:
                status, final_url, content_type, body = \
                    self._public_fetcher(url)
        except ExternalHttpError as exc:
            return self._http_failure(
                capability_id, ExternalWriteRequest(url=url), exc.status,
                exc.body)
        except ValueError as exc:
            return self._refuse(capability_id, str(exc)[:80],
                                failure_detail(exc))
        except Exception as exc:
            status = getattr(exc, "code", None) or getattr(
                exc, "status", None)
            if isinstance(status, int) and 100 <= status < 600:
                return self._http_failure(
                    capability_id, ExternalWriteRequest(url=url), status,
                    str(exc)[:500])
            return self._fail(capability_id, "fetch_failed", exc, url)
        if status in (401, 403):
            return self._http_failure(
                capability_id, ExternalWriteRequest(url=url), status)
        # The fetcher returns retain+1 bytes when the body is larger
        # than the retained window; that extra byte is the truncation
        # witness, not content to slice from.
        truncated = len(body) > retain
        body = body[:retain]
        mime = (content_type or "").split(";")[0].strip().lower()
        if mime and not (mime.startswith("text/") or mime in {
                "application/json", "application/xhtml+xml",
                "application/xml", "application/rss+xml",
                "application/atom+xml"}):
            detail = (f"http_{status} {final_url} {mime} "
                      f"{len(body)} bytes; text read-back not applicable")
            self._emit_generic(capability_id, "done", "ok", url)
            return Receipt("done", "ok", url=final_url,
                           capability=capability_id, detail=detail)
        text = _decode_body(body, content_type)
        if "html" in mime or text.lstrip()[:15].lower().startswith(
                ("<!doctype html", "<html")):
            text = html_to_text(text)
        content = text[offset:offset + limit]
        end = offset + len(content)
        if truncated:
            # Extracted length is only a lower bound on the page;
            # present it as such, and keep paging possible while the
            # retained window can still grow with offset.  When the
            # offset is already past everything retained at the
            # retain cap, say the tail is unreachable instead of
            # returning a silent empty page.
            detail = (f"http_{status} {final_url} chars[{offset}:{end}] "
                      f"of at least {len(text)} (body larger than "
                      "fetch window; total chars unknown)"
                      + ("; offset beyond extracted text in retained "
                         "window, tail unreachable at this offset"
                         if not content else f" next_offset={end}"))
        else:
            detail = (f"http_{status} {final_url} chars[{offset}:{end}] "
                      f"of {len(text)}"
                      + (f" next_offset={end}" if end < len(text)
                         else ""))
        self._emit_generic(capability_id, "done", "ok", url)
        return Receipt("done", "ok", url=final_url,
                       capability=capability_id, detail=detail,
                       content=content)

    def execute(self, capability_id: str, request) -> Receipt:
        method = {
            "pc.present_search": self.present_search,
            "pc.open_url": self.open_url,
            "pc.reveal_path": self.reveal_path,
            "pc.open_file_readonly": self.open_file_readonly,
            "pc.launch_app": self.launch_app,
            "pc.list_apps": self.list_apps,
            "pc.clipboard_write": self.clipboard_write,
            "pc.read_file": self.read_file,
            "pc.list_dir": self.list_dir,
            "pc.clipboard_read": self.clipboard_read,
            "pc.create_file": self.create_file,
            "pc.write_file": self.write_file,
            "pc.delete_path": self.delete_path,
            "pc.external_write": self.external_write,
            "pc.purchase": self.purchase,
            "pc.fetch_url": self.fetch_url,
            "pc.search_web": self.search_web,
        }.get(capability_id)
        if method is None:
            self._log({"capability": str(capability_id)[:64],
                       "status": "refused", "reason": "unknown_capability",
                       "at": self._clock()})
            return Receipt("refused", "unknown_capability",
                           capability=str(capability_id)[:64])
        return method(request)

    def _emit(self, status: str, reason: str, request: PresentSearchRequest,
              url: Optional[str] = None) -> None:
        self._log({
            "capability": PRESENT_SEARCH_CONTRACT.capability_id,
            "status": status,
            "reason": reason,
            "provider": request.provider,
            "origin": request.origin.value,
            "query_sha256": hashlib.sha256(
                (request.query if isinstance(request.query, str) else "")
                .encode("utf-8")).hexdigest(),
            "effects": sorted(e.value for e in required_effects(request)),
            "at": self._clock(),
        })


def make_default_broker(*, profile_dir: str, output_dir: str,
                        allowed_roots=(), log=None,
                        launcher=None) -> Broker:
    """Host construction for normal operation (dedicated profile only)."""
    return Broker(
        launcher=launcher or subprocess_launcher,
        edge_executable=find_edge_executable(),
        dedicated_profile_dir=str(profile_dir),
        log=log, allowed_roots=allowed_roots, output_dir=str(output_dir))
