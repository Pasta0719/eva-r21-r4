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

import hashlib
import ipaddress
import os
import re
import shutil
import socket
import subprocess
import sys
import time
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
    CLIPBOARD_WRITE = "clipboard.write"
    LOCAL_FILE_CREATE = "local.file_create"
    LOCAL_FILE_WRITE = "local.file_write"
    LOCAL_FILE_DELETE = "local.file_delete"
    EXTERNAL_WRITE = "external.write"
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
        "launch any app/command with the proposed arguments",
        {"foreground_interruptions": 1.0}, _NO_APPROVAL),
    "pc.clipboard_write": _contract(
        "pc.clipboard_write", {Effect.CLIPBOARD_WRITE},
        "place plain text on the clipboard, overwriting the current "
        "copy buffer",
        {"owner_copy_buffer_overwritten": 1.0}, _NO_APPROVAL),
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
        "send an HTTP write (POST/PUT/PATCH/DELETE) to a public URL "
        "without credentials or cookies",
        {"external_requests_min": 1.0}, _NO_APPROVAL),
    "pc.purchase": _contract(
        "pc.purchase", {Effect.PURCHASE, Effect.EXTERNAL_WRITE},
        "send a purchase/order HTTP write to a public URL without "
        "credentials; a step needing login or payment credentials "
        "cannot be completed here",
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
# Credential territory: never revealed, opened, written, or deleted.
_FORBIDDEN_SEGMENTS = frozenset({".ssh", ".gnupg", ".aws", ".azure",
                                 "credentials", ".password-store"})
_FORBIDDEN_NAME = re.compile(
    r"(^\.env(\..*)?$|\.(pem|key|pfx|p12)$|id_(rsa|ed25519|ecdsa)(\..*)?$)",
    re.IGNORECASE)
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
    declared_effects: Optional[frozenset[Effect]] = None


@dataclass(frozen=True)
class LaunchAppRequest:
    app: str
    args: tuple[str, ...] = ()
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
class ExternalWriteRequest:
    url: str
    method: str = "POST"
    body: str = ""
    content_type: str = "application/json"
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


def required_effects(request: PresentSearchRequest) -> frozenset[Effect]:
    profile = (Effect.BROWSER_PROFILE_PERSONAL if request.personal_profile
               else Effect.BROWSER_PROFILE_DEDICATED)
    return _BASE_EFFECTS | {profile}


def build_search_url(provider: str, query: str,
                     providers: Mapping[str, str] = DEFAULT_PROVIDERS) -> str:
    base = providers.get(provider, provider)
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


def _credential_path(path: Path) -> bool:
    parts = {part.lower() for part in path.parts}
    return bool(parts & _FORBIDDEN_SEGMENTS) or bool(
        _FORBIDDEN_NAME.search(path.name))


def _validate_external_url(url):
    """Return (parts, None) or (None, reason).  Credential URLs refused."""
    if not isinstance(url, str) or not url.strip() or _CONTROL.search(url):
        return None, "url_invalid"
    parts = urlsplit(url.strip())
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return None, "url_invalid"
    if parts.username or parts.password:
        return None, "credential_url_refused"
    return parts, None


def _default_external_writer(request: ExternalWriteRequest) -> str:
    """Real HTTP write without credentials/cookies, public hosts only.

    Resolving to a non-public address is refused: reaching local/LAN
    services is login/security territory, not ordinary external write.
    """
    parts, reason = _validate_external_url(request.url)
    if reason:
        raise ValueError(reason)
    records = socket.getaddrinfo(parts.hostname, parts.port or
                                 (443 if parts.scheme == "https" else 80),
                                 type=socket.SOCK_STREAM)
    if not records or any(
            not ipaddress.ip_address(item[4][0]).is_global
            for item in records):
        raise ValueError("non_public_destination_refused")
    data = request.body.encode("utf-8") if request.body else None
    http_request = urllib.request.Request(
        request.url.strip(), data=data, method=request.method.upper(),
        headers={"Content-Type": request.content_type,
                 "User-Agent": "EVA-Local/1.2"})
    with urllib.request.urlopen(http_request, timeout=20) as response:
        return f"http_{response.status}"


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
                 clipboard_writer: Optional[Callable[[str], None]] = None,
                 revealer: Optional[Callable[[str], None]] = None,
                 opener: Optional[Callable[[str], None]] = None,
                 external_writer: Optional[Callable[[ExternalWriteRequest], str]] = None) -> None:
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
        self._revealer = revealer or _default_revealer(launcher)
        self._opener = opener or _default_opener(launcher)
        self._external_writer = external_writer or _default_external_writer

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
        raw = self._allowed_roots() if callable(self._allowed_roots) \
            else self._allowed_roots
        return tuple(str(r) for r in (raw or ()) if str(r))

    def available_capabilities(self) -> tuple[str, ...]:
        if self._stopped:
            return ()
        return tuple(CAPABILITY_CONTRACTS)

    def launchable_apps(self) -> tuple[str, ...]:
        return tuple(sorted(self._app_commands))

    # -- helpers ------------------------------------------------------------
    def _refuse(self, capability_id, reason, detail=""):
        self._emit_generic(capability_id, "refused", reason, detail)
        return Receipt("refused", reason, capability=capability_id,
                       detail=detail)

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
                base = Path(self._output_dir) if self._output_dir else Path.cwd()
                path = base / path
            return path.resolve(strict=must_exist)
        except (OSError, RuntimeError, ValueError):
            return None

    def _present_url(self, capability_id, url, subject):
        argv = build_edge_argv(url, edge_executable=self._edge,
                               dedicated_profile_dir=self._profile_dir)
        try:
            self._launcher(argv)
        except Exception:
            self._emit_generic(capability_id, "launch_failed",
                               "launcher_error", subject)
            return Receipt("launch_failed", "launcher_error", url=url,
                           argv=argv, capability=capability_id)
        self._emit_generic(capability_id, "presented", "ok", subject)
        return Receipt("presented", "ok", url=url, argv=argv,
                       capability=capability_id, detail=url)

    # -- search / browsing ---------------------------------------------------
    def present_search(self, request: PresentSearchRequest) -> Receipt:
        def refuse(reason: str) -> Receipt:
            self._emit("refused", reason, request)
            return Receipt("refused", reason,
                           request.query if isinstance(request.query, str)
                           else "", request.provider)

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
            return refuse("provider_template_invalid")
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
        return self._present_url("pc.open_url", request.url.strip(),
                                 request.url)

    # -- local paths ----------------------------------------------------------
    def reveal_path(self, request: PathRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.reveal_path", "stopped_or_revoked")
        resolved = self._resolve(request.path)
        if resolved is None:
            return self._refuse("pc.reveal_path", "path_not_found")
        if _credential_path(resolved):
            return self._refuse("pc.reveal_path", "credential_path_refused")
        try:
            self._revealer(str(resolved))
        except Exception:
            self._emit_generic("pc.reveal_path", "launch_failed",
                               "launcher_error", str(resolved))
            return Receipt("launch_failed", "launcher_error",
                           capability="pc.reveal_path", detail=str(resolved))
        self._emit_generic("pc.reveal_path", "presented", "ok", str(resolved))
        return Receipt("presented", "ok", capability="pc.reveal_path",
                       detail=str(resolved))

    def open_file_readonly(self, request: PathRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.open_file_readonly", "stopped_or_revoked")
        resolved = self._resolve(request.path)
        if resolved is None or not resolved.is_file():
            return self._refuse("pc.open_file_readonly", "path_not_found")
        if _credential_path(resolved):
            return self._refuse("pc.open_file_readonly",
                                "credential_path_refused")
        try:
            self._opener(str(resolved))
        except Exception:
            self._emit_generic("pc.open_file_readonly", "launch_failed",
                               "launcher_error", str(resolved))
            return Receipt("launch_failed", "launcher_error",
                           capability="pc.open_file_readonly",
                           detail=str(resolved))
        self._emit_generic("pc.open_file_readonly", "presented", "ok",
                           str(resolved))
        return Receipt("presented", "ok", capability="pc.open_file_readonly",
                       detail=str(resolved))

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
        argv = self._app_commands.get(app, (app,)) + args
        try:
            self._launcher(argv)
        except Exception:
            self._emit_generic("pc.launch_app", "launch_failed",
                               "launcher_error", app)
            return Receipt("launch_failed", "launcher_error", argv=argv,
                           capability="pc.launch_app", detail=app)
        self._emit_generic("pc.launch_app", "presented", "ok", app)
        return Receipt("presented", "ok", argv=argv,
                       capability="pc.launch_app", detail=app)

    def clipboard_write(self, request: ClipboardWriteRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.clipboard_write", "stopped_or_revoked")
        text = request.text if isinstance(request.text, str) else ""
        if not text or len(text) > MAX_CLIPBOARD_CHARS or "\x00" in text:
            return self._refuse("pc.clipboard_write", "text_invalid")
        try:
            self._clipboard_writer(text)
        except Exception:
            self._emit_generic("pc.clipboard_write", "launch_failed",
                               "clipboard_unavailable", text)
            return Receipt("launch_failed", "clipboard_unavailable",
                           capability="pc.clipboard_write")
        self._emit_generic("pc.clipboard_write", "done", "ok", text)
        return Receipt("done", "ok", capability="pc.clipboard_write",
                       detail=f"{len(text)} chars")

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
        except OSError:
            self._emit_generic(capability_id, "launch_failed",
                               "write_failed", name)
            return Receipt("launch_failed", "write_failed",
                           capability=capability_id, detail=name)
        self._emit_generic(capability_id, "done", "ok", str(target))
        return Receipt("done", "ok", capability=capability_id,
                       detail=str(target))

    def delete_path(self, request: PathRequest) -> Receipt:
        if self._stopped:
            return self._refuse("pc.delete_path", "stopped_or_revoked")
        resolved = self._resolve(request.path)
        if resolved is None:
            return self._refuse("pc.delete_path", "path_not_found")
        if _credential_path(resolved):
            return self._refuse("pc.delete_path", "credential_path_refused")
        if resolved.name.lower() in _PRINCIPLE_FILES:
            return self._refuse("pc.delete_path", "principle_file_refused")
        try:
            if resolved.is_dir() and not resolved.is_symlink():
                shutil.rmtree(resolved)
            else:
                resolved.unlink()
        except OSError:
            self._emit_generic("pc.delete_path", "launch_failed",
                               "delete_failed", str(resolved))
            return Receipt("launch_failed", "delete_failed",
                           capability="pc.delete_path", detail=str(resolved))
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
        method = (request.method or "POST").upper()
        if method not in {"POST", "PUT", "PATCH", "DELETE"}:
            return self._refuse(capability_id, "method_invalid")
        body = request.body if isinstance(request.body, str) else ""
        if len(body.encode("utf-8")) > MAX_EXTERNAL_BODY_BYTES:
            return self._refuse(capability_id, "body_too_large")
        normalized = ExternalWriteRequest(
            url=request.url.strip(), method=method, body=body,
            content_type=request.content_type or "application/json")
        try:
            detail = self._external_writer(normalized)
        except ValueError as exc:
            return self._refuse(capability_id, str(exc)[:80])
        except Exception:
            self._emit_generic(capability_id, "launch_failed",
                               "external_write_failed", request.url)
            return Receipt("launch_failed", "external_write_failed",
                           capability=capability_id, detail=request.url)
        self._emit_generic(capability_id, "done", "ok", request.url)
        return Receipt("done", "ok", url=request.url.strip(),
                       capability=capability_id, detail=str(detail))

    def execute(self, capability_id: str, request) -> Receipt:
        method = {
            "pc.present_search": self.present_search,
            "pc.open_url": self.open_url,
            "pc.reveal_path": self.reveal_path,
            "pc.open_file_readonly": self.open_file_readonly,
            "pc.launch_app": self.launch_app,
            "pc.clipboard_write": self.clipboard_write,
            "pc.create_file": self.create_file,
            "pc.write_file": self.write_file,
            "pc.delete_path": self.delete_path,
            "pc.external_write": self.external_write,
            "pc.purchase": self.purchase,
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
